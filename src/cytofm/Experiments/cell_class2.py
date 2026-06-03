"""
tabpfn_celltype_preprocessed.py
================================

This script performs cell‑type classification on single‑cell cytometry or
expression data using the TabPFN foundation model.  It follows the same
preprocessing pipeline employed in the ImmuneFM fine‑tuning scripts,
including arcsinh transformation, marker selection via a vocabulary,
min–max scaling using pretraining scalers, and discretisation into bins.

The script supports two classification modes:

1. **Binned expressions** – Each cell is represented by a fixed‑length
   vector of binned expression values (one per marker), scaled and
   discretised using scalers from a pretraining run.  This vector is
   passed directly to TabPFN for classification.

2. **ImmuneFM embeddings** – The same binned expression vectors are
   converted into variable‑length sequences (with masking for missing
   markers) and fed through a pre‑trained ImmuneFM transformer.  The
   resulting CLS token from the transformer is used as a dense
   embedding, and TabPFN is trained on these embeddings.

Filtering options allow you to focus on the most abundant cell types or
exclude specific populations:

* ``--top_class K`` retains only the K most frequent cell types.
* ``--cell_exclude`` takes a comma‑separated list of cell type names to
  remove from the analysis.

All preprocessing steps (arcsinh transformation, scaling, binning) are
identical to those used in the attached ImmuneFM fine‑tuning scripts.

Example usage::

    python tabpfn_celltype_preprocessed.py \
        --adata_files data/donor1.h5ad data/donor2.h5ad \
        --vocab_json vocab.json \
        --pretrain_run_dir pretrain_runs/immune_fm_run \
        --scaler_name scaler_robust__uniform \
        --checkpoint path/to/immune_fm_checkpoint.pt \
        --top_class 10 \
        --cell_exclude Beads,Cleanup5 \
        --output_dir results

Required inputs
---------------

* ``adata_files``: One or more AnnData files with expression data in
  ``adata.X`` and cell type labels in ``adata.obs['celltype']``.  The
  files must contain marker names in ``adata.var['marker_name']`` or
  ``adata.var_names``.
* ``vocab_json``: JSON mapping marker names to integer IDs.  Only
  markers present in this vocabulary and the pretraining scalers are
  retained.
* ``pretrain_run_dir`` and ``scaler_name``: Directory and subfolder
  containing the scalers from a pretraining run (``min_per_marker.npy``,
  ``max_per_marker.npy``, ``bin_edges.npy``, ``marker_ids.npy``).  These
  arrays define the scaling and binning used by ImmuneFM and must match
  the fine‑tuning scripts.
* ``checkpoint`` (optional): Path to a trained ImmuneFM model.

The output consists of confusion matrix PNG files saved in
``output_dir`` for the binned features and (if provided) the ImmuneFM
embeddings.  Balanced accuracy scores are printed to the console.

Dependencies
------------
This script requires the following Python packages:

* ``anndata`` for reading AnnData files
* ``numpy`` and ``pandas``
* ``torch`` and the local ``ImmuneFM`` implementation
* ``tabpfn`` for the TabPFNClassifier (install from
  https://github.com/PriorLabs/TabPFN)
* ``scikit‑learn`` for train/test splitting and metrics
* ``matplotlib`` for plotting confusion matrices

If any of these packages are missing, the script will raise an
ImportError with guidance.
"""

import argparse
import json
import os
from typing import List, Tuple, Dict, Any, Set

import numpy as np
import pandas as pd

try:
    import anndata  # type: ignore
except ImportError:
    anndata = None  # type: ignore

try:
    import torch  # type: ignore
except ImportError:
    torch = None  # type: ignore

try:
    import matplotlib.pyplot as plt  # type: ignore
except ImportError:
    plt = None  # type: ignore

try:
    from sklearn.preprocessing import LabelEncoder  # type: ignore
    from sklearn.model_selection import train_test_split  # type: ignore
    from sklearn.metrics import confusion_matrix, balanced_accuracy_score  # type: ignore
    from sklearn.multiclass import OneVsRestClassifier  # type: ignore
    from sklearn.linear_model import LogisticRegression  # type: ignore
except ImportError:
    LabelEncoder = None  # type: ignore
    train_test_split = None  # type: ignore
    confusion_matrix = None  # type: ignore
    balanced_accuracy_score = None  # type: ignore
    OneVsRestClassifier = None  # type: ignore
    LogisticRegression = None  # type: ignore

try:
    from tabpfn import TabPFNClassifier  # type: ignore
except ImportError:
    # If tabpfn is not installed, define a dummy class that raises an
    # informative error upon instantiation.  This allows the script to
    # still parse arguments without immediately failing.
    class TabPFNClassifier:  # type: ignore
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise ImportError(
                "The `tabpfn` package is required for this script but is not\n"
                "installed in the current environment.  Please install it from\n"
                "https://github.com/PriorLabs/TabPFN before running."
            )


# Import ImmuneFM from the local file if available
try:
    from cytofm.models.cytofm import ImmuneFM  # type: ignore
except Exception:
    ImmuneFM = None  # type: ignore

# Additional imports for fine‑tuning and sampling
try:
    import torch.nn as nn  # type: ignore
    import torch.optim as optim  # type: ignore
    from torch.utils.data import Dataset, DataLoader, Subset  # type: ignore
except Exception:
    nn = None  # type: ignore
    optim = None  # type: ignore
    Dataset = None  # type: ignore
    DataLoader = None  # type: ignore
    Subset = None  # type: ignore


def load_vocab(vocab_json: str) -> Dict[str, int]:
    """Load vocabulary mapping marker names to integer IDs.

    Parameters
    ----------
    vocab_json : str
        Path to a JSON file where keys are marker names and values are
        integer IDs.

    Returns
    -------
    vocab : dict
        Mapping from marker name (string) to integer ID.
    """
    with open(vocab_json, "r") as f:
        vocab_data = json.load(f)
    # Normalise keys to strings and values to ints
    return {str(k): int(v) for k, v in vocab_data.items()}


def load_scalers(pretrain_run_dir: str, scaler_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, int], int]:
    """Load pretraining scalers for marker‑wise min/max and bin edges.

    The scalers must reside under
    ``{pretrain_run_dir}/{scaler_name}`` and contain ``min_per_marker.npy``,
    ``max_per_marker.npy``, ``bin_edges.npy``, and ``marker_ids.npy``.  The
    returned ``id2idx`` mapping converts global marker IDs (from the
    vocabulary) into contiguous indices used by the scalers.

    Parameters
    ----------
    pretrain_run_dir : str
        Path to the base directory of the pretraining run.  This should
        contain subdirectories with scaler data.
    scaler_name : str
        Name of the subdirectory under ``pretrain_run_dir`` containing
        the scaler files.

    Returns
    -------
    min_vals : np.ndarray, shape (n_markers,)
        Minimum value for each marker.
    max_vals : np.ndarray, shape (n_markers,)
        Maximum value for each marker.
    bin_edges : np.ndarray, shape (n_markers, n_bins+1)
        Bin edges used for discretisation after scaling.  Edges are
        expressed in the scaled [0, 1] domain.
    id2idx : dict
        Mapping from global marker ID (as used in the vocabulary) to
        continuous index into ``min_vals`` / ``max_vals`` / ``bin_edges``.
    n_bins : int
        Number of bins per marker (derived from ``bin_edges``).
    """
    scaler_path = os.path.join(pretrain_run_dir, scaler_name)
    min_path = os.path.join(scaler_path, "min_per_marker.npy")
    max_path = os.path.join(scaler_path, "max_per_marker.npy")
    edges_path = os.path.join(scaler_path, "bin_edges.npy")
    ids_path = os.path.join(scaler_path, "marker_ids.npy")
    if not (os.path.isfile(min_path) and os.path.isfile(max_path) and os.path.isfile(edges_path) and os.path.isfile(ids_path)):
        raise FileNotFoundError(
            f"Scaler files not found in {scaler_path}.  Expected min_per_marker.npy, max_per_marker.npy, bin_edges.npy and marker_ids.npy."
        )
    min_vals = np.load(min_path)
    max_vals = np.load(max_path)
    bin_edges = np.load(edges_path)
    marker_ids = np.load(ids_path)
    # Build mapping from global marker ID to index
    id2idx = {int(mid): idx for idx, mid in enumerate(marker_ids)}
    n_bins = bin_edges.shape[1] - 1
    return min_vals, max_vals, bin_edges, id2idx, n_bins


def count_celltypes(adata_files: List[str]) -> Dict[str, int]:
    """Count the frequency of each cell type across multiple AnnData files.

    Parameters
    ----------
    adata_files : list of str
        Paths to ``.h5ad`` files.

    Returns
    -------
    counts : dict
        Mapping from cell type name to the number of cells of that type.
    """
    if anndata is None:
        raise ImportError("anndata is required to read .h5ad files.")
    counts: Dict[str, int] = {}
    for path in adata_files:
        ad = anndata.read_h5ad(path)
        if "celltype" not in ad.obs:
            raise KeyError(f"Missing 'celltype' column in {path}.")
        for ct in ad.obs["celltype"].astype(str):
            counts[ct] = counts.get(ct, 0) + 1
    return counts


# def determine_allowed_celltypes(
#     counts: Dict[str, int], top_class: int = None, exclude: List[str] = None
# ) -> List[str]:
#     """Determine which cell types to retain based on frequency and exclusions.

#     Parameters
#     ----------
#     counts : dict
#         Mapping from cell type name to frequency.
#     top_class : int, optional
#         If provided and positive, only the ``top_class`` most frequent
#         cell types are retained.  Otherwise, all cell types are
#         considered.
#     exclude : list of str, optional
#         Cell types to remove from the analysis regardless of frequency.

#     Returns
#     -------
#     allowed : list of str
#         Names of cell types that should be included in the classification.
#     """
#     # Start with either all cell types or the top K
#     if top_class is not None and top_class > 0:
#         # Sort by frequency descending
#         sorted_counts = sorted(counts.items(), key=lambda x: x[1], reverse=True)
#         allowed = [ct for ct, _ in sorted_counts[:top_class]]
#     else:
#         allowed = list(counts.keys())
#     # Remove excluded types
#     if exclude:
#         exclude_set = {ct.strip() for ct in exclude if ct}
#         allowed = [ct for ct in allowed if ct not in exclude_set]
#     return allowed


def determine_allowed_celltypes(
    counts: Dict[str, int], top_class: int = None, exclude: List[str] = None
) -> List[str]:
    """Determine which cell types to retain based on exclusions and frequency.

    Exclusion is applied first, then top-k selection is performed on the
    remaining cell types.
    """
    # First remove excluded cell types from the counts
    if exclude:
        exclude_set = {ct.strip() for ct in exclude if ct}
        filtered_counts = {ct: n for ct, n in counts.items() if ct not in exclude_set}
    else:
        filtered_counts = dict(counts)

    # Then select top K from the filtered set
    if top_class is not None and top_class > 0:
        sorted_counts = sorted(filtered_counts.items(), key=lambda x: x[1], reverse=True)
        allowed = [ct for ct, _ in sorted_counts[:top_class]]
    else:
        allowed = list(filtered_counts.keys())

    return allowed

def process_cells(
    adata_files: List[str],
    vocab: Dict[str, int],
    min_vals: np.ndarray,
    max_vals: np.ndarray,
    bin_edges: np.ndarray,
    id2idx: Dict[int, int],
    arcsinh_cofactor: float,
    allowed_celltypes: List[str],
    ) -> Tuple[np.ndarray, np.ndarray, List[Tuple[List[int], List[int]]], np.ndarray]:
    """Process cells to produce binned features and lists for embedding computation.

    Parameters
    ----------
    adata_files : list of str
        Paths to ``.h5ad`` files containing expression data.
    vocab : dict
        Mapping from marker names to global IDs.
    min_vals, max_vals, bin_edges : np.ndarray
        Pretraining scalers.  See ``load_scalers`` for details.
    id2idx : dict
        Mapping from global marker ID to contiguous index into the scaler arrays.
    arcsinh_cofactor : float
        Cofactor used in the arcsinh transformation.
    allowed_celltypes : list of str
        List of cell type names to retain.  Cells with types not in
        this list will be ignored.

    Returns
    -------
    X_binned : np.ndarray, shape (n_cells, n_markers)
        Binned expression features for each cell.  Columns correspond
        to the indices in ``min_vals``/``max_vals``/``bin_edges``.
        Missing markers for a cell are filled with zero (lowest bin).
    y : np.ndarray, shape (n_cells,)
        Cell type labels (strings) for each processed cell.
    embed_data : list of (list[int], list[int])
        For each processed cell, a tuple containing a list of marker
        indices (relative to ``id2idx``) and the corresponding binned
        values.  This is used later to construct inputs for the
        ImmuneFM transformer.
    """
    if anndata is None:
        raise ImportError("anndata is required to read .h5ad files.")
    n_markers = len(min_vals)
    # continuous scaled features (raw) and binned features
    features: List[np.ndarray] = []  # binned features
    raw_features: List[np.ndarray] = []  # continuous scaled features
    labels: List[str] = []
    embed_data: List[Tuple[List[int], List[int]]] = []
    allowed_set = set(allowed_celltypes)
    for path in adata_files:
        ad = anndata.read_h5ad(path)
        # Determine marker names and map to global IDs
        if "marker_name" in ad.var:
            marker_names = ad.var["marker_name"].astype(str).tolist()
        else:
            marker_names = list(map(str, ad.var_names))
        # Map to global IDs via vocabulary; None if unknown
        global_ids_all = [vocab.get(name) for name in marker_names]
        # Build list of (column_index_in_adata, marker_index_in_scaler)
        valid_pairs: List[Tuple[int, int]] = []
        for col_idx, gid in enumerate(global_ids_all):
            if gid is None:
                continue
            # Only include markers present in the scaler
            if gid in id2idx:
                m_idx = id2idx[gid]
                valid_pairs.append((col_idx, m_idx))
        # Iterate over cells
        n_cells = ad.n_obs
        # Pre‑extract cell types as strings
        celltypes = ad.obs["celltype"].astype(str).to_numpy()
        for i in range(n_cells):
            ct = celltypes[i]
            if ct not in allowed_set:
                continue  # skip cells outside allowed cell types
            # Extract expression values
            expr = ad.X[i]
            # Convert to dense array if necessary
            if hasattr(expr, "toarray"):
                expr_arr = expr.toarray().ravel().astype(np.float32)
            else:
                expr_arr = np.asarray(expr).ravel().astype(np.float32)
            # Apply arcsinh transformation
            expr_arr = np.arcsinh(expr_arr / arcsinh_cofactor).astype(np.float32)
            # Initialise fixed‑length feature vector filled with zeros
            feat_binned = np.zeros(n_markers, dtype=np.int64)
            feat_raw = np.zeros(n_markers, dtype=np.float32)
            # Lists for embedding input
            m_idx_list: List[int] = []
            bin_vals_list: List[int] = []
            # Fill features and embedding lists only for valid markers
            for col_idx, m_idx in valid_pairs:
                val = float(expr_arr[col_idx])
                mn = float(min_vals[m_idx])
                mx = float(max_vals[m_idx])
                # Scale to [0,1]
                scaled = (val - mn) / (mx - mn + 1e-6)
                if scaled < 0.0:
                    scaled = 0.0
                elif scaled > 1.0:
                    scaled = 1.0
                # Determine bin index using precomputed edges
                edges = bin_edges[m_idx]
                # np.searchsorted returns index in [0, len(edges)]
                b = int(np.searchsorted(edges, scaled, side="right")) - 1
                if b < 0:
                    b = 0
                elif b >= len(edges) - 1:
                    b = len(edges) - 2  # last bin index
                # Assign to feature vector
                feat_binned[m_idx] = b
                feat_raw[m_idx] = scaled  # continuous scaled value
                # Save for embedding input
                m_idx_list.append(m_idx)
                bin_vals_list.append(b)
            # Append results
            features.append(feat_binned)
            raw_features.append(feat_raw)
            labels.append(ct)
            embed_data.append((m_idx_list, bin_vals_list))
    # Convert lists to arrays
    X_binned = np.asarray(features, dtype=np.int64)
    X_raw = np.asarray(raw_features, dtype=np.float32)
    y = np.asarray(labels, dtype=object)
    return X_binned, y, embed_data, X_raw


def train_and_evaluate_tabpfn(
    X: np.ndarray,
    y: np.ndarray,
    class_names: List[str],
    output_prefix: str,
    test_size: float = 0.2,
    random_state: int = 42,
    save_conf_values: bool = False,
) -> np.ndarray:
    """Train a TabPFN classifier on the given features and save a confusion matrix.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape (n_samples, n_features).
    y : np.ndarray
        Integer‑encoded labels for the samples.
    class_names : list of str
        Names of the classes corresponding to the label indices.
    output_prefix : str
        Prefix for saving the confusion matrix image.  The actual
        filename will be ``{output_prefix}_confusion_matrix.png``.
    test_size : float, optional
        Fraction of data to reserve for testing.  Default is 0.2.
    random_state : int, optional
        Seed controlling the train/test split.  Default is 42.

    Returns
    -------
    None
    """
    if TabPFNClassifier is None:
        raise ImportError("TabPFNClassifier could not be imported.  Ensure tabpfn is installed.")
    if train_test_split is None or LabelEncoder is None:
        raise ImportError("scikit‑learn is required for train/test splitting and label encoding.")
    # Train/test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    print(X_train.shape)
    # Instantiate TabPFN classifier; use GPU if available
    device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
    clf = TabPFNClassifier(device=device)
    # Fit and predict
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    # Compute confusion matrix and balanced accuracy
    conf = confusion_matrix(y_test, y_pred, labels=np.arange(len(class_names)))
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    print(f"Balanced accuracy ({os.path.basename(output_prefix)}): {bal_acc:.4f}")
    # Plot confusion matrix
    if plt is not None:
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111)
        im = ax.imshow(conf, interpolation="nearest", cmap="Blues")
        ax.set_title(os.path.basename(output_prefix) + " Confusion Matrix")
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        tick_marks = np.arange(len(class_names))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(class_names)
        ax.set_ylabel("True label")
        ax.set_xlabel("Predicted label")
        fig.tight_layout()
        out_path = f"{output_prefix}_confusion_matrix.png"
        fig.savefig(out_path)
        plt.close(fig)
        print(f"Confusion matrix saved to {out_path}")
    else:
        print("Matplotlib not available; skipping confusion matrix plot.")
    # Optionally save raw confusion matrix values
    if save_conf_values:
        # Save as .npy for lossless storage
        npy_path = f"{output_prefix}_confusion_matrix_values.npy"
        np.save(npy_path, conf)
        # Also save as CSV for easy inspection
        csv_path = f"{output_prefix}_confusion_matrix_values.csv"
        # Use pandas to write CSV with class labels as row/column names
        try:
            import pandas as pd  # type: ignore
            df_conf = pd.DataFrame(conf, index=class_names, columns=class_names)
            df_conf.to_csv(csv_path)
        except Exception:
            # Fallback: write simple CSV without labels
            np.savetxt(csv_path, conf, delimiter=",", fmt="%d")
        print(f"Confusion matrix values saved to {npy_path} and {csv_path}")
    return conf


def compute_immunefm_embeddings(
    embed_data: List[Tuple[List[int], List[int]]],
    n_markers: int,
    n_bins: int,
    checkpoint_path: str,
    batch_size: int = 256,
) -> np.ndarray:
    """Compute ImmuneFM embeddings for a list of cells.

    Each cell is represented by a pair of lists: the first contains marker
    indices (according to the pretraining scaler ordering), and the
    second contains the corresponding binned values.  Missing markers
    (those not present in the list) will be masked by assigning a
    special value ``-1`` and setting the attention mask to zero.

    Parameters
    ----------
    embed_data : list of (list[int], list[int])
        For each cell, a tuple of marker indices and binned values.
    n_markers : int
        Total number of markers (length of the full feature vector).
    n_bins : int
        Number of bins used for discretisation.  The ImmuneFM model
        expects input bin indices in 0..n_bins-1, with ``-1`` used for
        missing markers.  These ``-1`` values will be converted to
        ``mask_bin_id`` inside ImmuneFM.
    checkpoint_path : str
        Path to the ImmuneFM checkpoint (.pt) to load.  If the file does
        not exist, an exception is raised.
    batch_size : int, optional
        Number of cells to process per batch.  Default is 256.

    Returns
    -------
    embeddings : np.ndarray, shape (n_cells, d_model)
        CLS token embeddings for each cell.  ``d_model`` is determined
        by the ImmuneFM architecture (typically 128).
    """
    if ImmuneFM is None:
        raise ImportError("ImmuneFM could not be imported.  Ensure immunefm.py is in your path.")
    if torch is None:
        raise ImportError("PyTorch is required to compute ImmuneFM embeddings.")
    # Validate checkpoint
    if not checkpoint_path or not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    # Instantiate the model
    model = ImmuneFM(n_markers=n_markers, n_bins=n_bins)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Load state dict
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    n_cells = len(embed_data)
    # Determine embedding dimension
    d_model = model.marker_emb.embedding_dim
    # Prepare constant marker_id tensor (0..n_markers-1) once
    marker_ids_template = torch.arange(n_markers, dtype=torch.long, device=device).unsqueeze(0)
    embeddings = np.zeros((n_cells, d_model), dtype=np.float32)
    # Process in batches
    with torch.no_grad():
        for start in range(0, n_cells, batch_size):
            end = min(start + batch_size, n_cells)
            batch_size_actual = end - start
            # Create bins and attention mask for batch
            bins_batch = np.full((batch_size_actual, n_markers), -1, dtype=np.int64)
            mask_batch = np.zeros((batch_size_actual, n_markers), dtype=np.int64)
            # Fill data
            for i, (m_idx_list, bin_vals_list) in enumerate(embed_data[start:end]):
                for m_idx, bval in zip(m_idx_list, bin_vals_list):
                    bins_batch[i, m_idx] = bval
                    mask_batch[i, m_idx] = 1
            # Convert to tensors
            bins_tensor = torch.from_numpy(bins_batch).to(device)
            mask_tensor = torch.from_numpy(mask_batch).to(device)
            # Expand marker IDs template to batch
            marker_ids = marker_ids_template.expand(batch_size_actual, -1)
            # Forward pass to get hidden states
            hidden = model(marker_ids, bins_tensor, mask_tensor, return_hidden=True)  # (B, M+1, D)
            # CLS token is at index 0
            cls_emb = hidden[:, 0, :].cpu().numpy()
            embeddings[start:end] = cls_emb
    return embeddings

# -----------------------------------------------------------------------------
#  Additional helper functions for sampling, plotting confusion matrices,
#  one‑vs‑rest classification with TabPFN, and ImmuneFM fine‑tuning
# -----------------------------------------------------------------------------

def stratified_sample_indices(
    labels: List[str], ratio: float, random_state: int = 42
) -> np.ndarray:
    """Return a stratified sample of indices according to the sampling ratio.

    If ``ratio`` is >= 1.0 or None, all indices are returned.  Otherwise,
    ``train_test_split`` from scikit‑learn is used to select a subset of the
    desired size while preserving class proportions.

    Parameters
    ----------
    labels : list or array
        Class labels for each sample.
    ratio : float
        Fraction of samples to retain.  Must be between 0 and 1.
    random_state : int, optional
        Seed controlling the random sampling.

    Returns
    -------
    idx : np.ndarray
        Array of selected indices.
    """
    if ratio is None or ratio >= 1.0:
        return np.arange(len(labels))
    if ratio <= 0:
        raise ValueError("sampling_ratio must be positive.")
    # Ensure we have the train_test_split function
    if train_test_split is None:
        raise ImportError("scikit‑learn is required for sampling.")
    idx = np.arange(len(labels))
    # Use train_test_split to obtain a subset with given train_size
    idx_sampled, _ = train_test_split(
        idx,
        train_size=ratio,
        stratify=labels,
        random_state=random_state,
    )
    return np.sort(idx_sampled)

def determine_present_marker_indices(
    adata_files: List[str],
    vocab: Dict[str, int],
    id2idx: Dict[int, int],
) -> List[int]:
    """
    Determine which marker indices are present in *all* of the provided AnnData files.

    For TabPFN classification we do not want to include markers that are missing
    from some datasets because those positions would otherwise be filled with
    zeros.  A marker is considered present if its name exists in every
    ``.h5ad`` file's var list, its global ID is found in the vocabulary and
    the scaler's ``id2idx`` mapping.  The returned list contains indices
    into the scaler arrays corresponding to markers that are common across
    all datasets.  Restricting to this intersection ensures that the raw
    feature matrix used for TabPFN contains no columns of entirely zero
    values.

    Parameters
    ----------
    adata_files : list of str
        Paths to .h5ad files.
    vocab : dict
        Mapping from marker name to global ID.
    id2idx : dict
        Mapping from global ID to index into the scaler arrays.

    Returns
    -------
    present_indices : list of int
        Sorted list of unique marker indices that are present in all
        datasets.  If no markers are common, an empty list is returned.
    """
    if anndata is None:
        raise ImportError("anndata is required to read .h5ad files.")
    common: Set[int] = set()
    for i, path in enumerate(adata_files):
        ad = anndata.read_h5ad(path)
        # Determine marker names for this dataset
        if "marker_name" in ad.var:
            marker_names = ad.var["marker_name"].astype(str).tolist()
        else:
            marker_names = list(map(str, ad.var_names))
        # Collect the set of indices for markers present in this dataset
        current: Set[int] = set()
        for name in marker_names:
            gid = vocab.get(name)
            if gid is not None and gid in id2idx:
                current.add(id2idx[gid])
        if i == 0:
            common = current
        else:
            common &= current
        # Early exit if intersection becomes empty
        if not common:
            break
    return sorted(common)


def plot_confusion_matrix(
    conf: np.ndarray,
    class_names: List[str],
    output_prefix: str,
    save_conf_values: bool = False,
) -> None:
    """Plot and optionally save a confusion matrix.

    This helper function centralises the plotting logic used across
    TabPFN and ImmuneFM evaluations.

    Parameters
    ----------
    conf : np.ndarray
        Confusion matrix of shape (n_classes, n_classes).
    class_names : list of str
        Class labels corresponding to the rows/columns of ``conf``.
    output_prefix : str
        Prefix for the output files.  The PNG will be saved as
        ``{output_prefix}_confusion_matrix.png`` and values will be
        stored in ``{output_prefix}_confusion_matrix_values.npy`` and
        ``.csv`` if ``save_conf_values`` is True.
    save_conf_values : bool, optional
        Whether to save the raw confusion matrix values.
    """
    # Plot using matplotlib if available
    if plt is not None:
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111)
        im = ax.imshow(conf, interpolation="nearest", cmap="Blues")
        ax.set_title(os.path.basename(output_prefix) + " Confusion Matrix")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        tick_marks = np.arange(len(class_names))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(class_names)
        ax.set_ylabel("True label")
        ax.set_xlabel("Predicted label")
        fig.tight_layout()
        out_path = f"{output_prefix}_confusion_matrix.png"
        fig.savefig(out_path)
        plt.close(fig)
        print(f"Confusion matrix saved to {out_path}")
    else:
        print("Matplotlib not available; skipping confusion matrix plot.")
    # Save numeric values if requested
    if save_conf_values:
        npy_path = f"{output_prefix}_confusion_matrix_values.npy"
        np.save(npy_path, conf)
        csv_path = f"{output_prefix}_confusion_matrix_values.csv"
        try:
            import pandas as pd  # type: ignore
            df_conf = pd.DataFrame(conf, index=class_names, columns=class_names)
            df_conf.to_csv(csv_path)
        except Exception:
            np.savetxt(csv_path, conf, delimiter=",", fmt="%d")
        print(f"Confusion matrix values saved to {npy_path} and {csv_path}")

def train_and_evaluate_logistic(
    X: np.ndarray,
    y: np.ndarray,
    class_names: List[str],
    output_prefix: str,
    test_size: float,
    random_state: int,
    save_conf_values: bool = False,
) -> None:
    """Train a logistic regression model and save the resulting confusion matrix."""
    if LogisticRegression is None:
        raise ImportError("scikit-learn is required to run logistic regression.")
    if train_test_split is None or confusion_matrix is None or balanced_accuracy_score is None:
        raise ImportError("scikit-learn is required for splitting and metrics.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    # Fit logistic regression model (multi-class handled automatically)
    clf = LogisticRegression(
        max_iter=1000,
        multi_class="auto",
        n_jobs=-1,
        solver="lbfgs",
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    # Compute confusion matrix and balanced accuracy
    conf = confusion_matrix(y_test, y_pred, labels=range(len(class_names)))
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    print(f"Balanced accuracy (logistic regression): {bal_acc:.4f}")

    # Plot and optionally save confusion matrix values
    plot_confusion_matrix(
        conf=conf,
        class_names=class_names,
        output_prefix=output_prefix,
        save_conf_values=save_conf_values,
    )


def train_and_evaluate_logistic_ovr(
    X: np.ndarray,
    y: np.ndarray,
    class_names: List[str],
    output_prefix: str,
    test_size: float,
    random_state: int,
    save_conf_values: bool = False,
) -> None:
    """Train a one‑vs‑rest logistic regression model for multi-class problems."""
    if LogisticRegression is None or OneVsRestClassifier is None:
        raise ImportError("scikit-learn is required for logistic regression and OVR.")
    if train_test_split is None or confusion_matrix is None or balanced_accuracy_score is None:
        raise ImportError("scikit-learn is required for splitting and metrics.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    base_clf = LogisticRegression(
        max_iter=1000,
        multi_class="auto",
        n_jobs=-1,
        solver="lbfgs",
    )
    clf = OneVsRestClassifier(base_clf, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    conf = confusion_matrix(y_test, y_pred, labels=range(len(class_names)))
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    print(f"Balanced accuracy (logistic regression OVR): {bal_acc:.4f}")

    plot_confusion_matrix(
        conf=conf,
        class_names=class_names,
        output_prefix=output_prefix,
        save_conf_values=save_conf_values,
    )


def train_and_evaluate_tabpfn_ovr(
    X: np.ndarray,
    y: np.ndarray,
    class_names: List[str],
    output_prefix: str,
    test_size: float = 0.2,
    random_state: int = 42,
    save_conf_values: bool = False,
) -> np.ndarray:
    """Train a One‑Vs‑Rest TabPFN classifier and save a confusion matrix.

    This function wraps the TabPFNClassifier in a scikit‑learn
    ``OneVsRestClassifier`` to support more than 10 classes.  The
    training and evaluation follow the same pattern as
    ``train_and_evaluate_tabpfn``.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix.
    y : np.ndarray
        Integer labels.
    class_names : list of str
        Names of the classes.
    output_prefix : str
        Prefix for saving the confusion matrix.
    test_size : float, optional
        Fraction of data to reserve for testing.
    random_state : int, optional
        Random seed.
    save_conf_values : bool, optional
        Whether to save the raw confusion matrix values.
    """
    if TabPFNClassifier is None:
        raise ImportError("TabPFNClassifier could not be imported.  Ensure tabpfn is installed.")
    if OneVsRestClassifier is None:
        raise ImportError("scikit‑learn is required for OneVsRest classification.")
    if train_test_split is None or LabelEncoder is None:
        raise ImportError("scikit‑learn is required for train/test splitting and label encoding.")
    # Train/test split (stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    # Determine device for TabPFN
    device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
    base_clf = TabPFNClassifier(device=device)
    ovr = OneVsRestClassifier(base_clf)
    # Fit and predict
    ovr.fit(X_train, y_train)
    y_pred = ovr.predict(X_test)
    # Compute confusion matrix and balanced accuracy
    conf = confusion_matrix(y_test, y_pred, labels=np.arange(len(class_names)))
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    print(f"Balanced accuracy (OVR {os.path.basename(output_prefix)}): {bal_acc:.4f}")
    # Plot and save
    plot_confusion_matrix(conf, class_names, output_prefix, save_conf_values=save_conf_values)
    return conf


class ImmuneFMDataset(Dataset):
    """Dataset for ImmuneFM fine‑tuning.

    Each sample consists of the full list of marker IDs, the binned
    expression values per marker (with -1 for missing values), an
    attention mask, and the target label.
    """

    def __init__(self, embed_data: List[Tuple[List[int], List[int]]], labels: np.ndarray, n_markers: int) -> None:
        if Dataset is None:
            raise ImportError("PyTorch is required to fine‑tune ImmuneFM.")
        self.embed_data = embed_data
        self.labels = labels.astype(np.int64)
        self.n_markers = n_markers

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m_idx_list, bin_vals_list = self.embed_data[idx]
        # Initialise bins and mask
        bins = np.full((self.n_markers,), -1, dtype=np.int64)
        mask = np.zeros((self.n_markers,), dtype=np.int64)
        for m_idx, bval in zip(m_idx_list, bin_vals_list):
            bins[m_idx] = bval
            mask[m_idx] = 1
        # Marker IDs are simply range(n_markers)
        marker_ids = np.arange(self.n_markers, dtype=np.int64)
        # Convert to tensors
        return (
            torch.from_numpy(marker_ids),
            torch.from_numpy(bins),
            torch.from_numpy(mask),
            torch.tensor(self.labels[idx], dtype=torch.long),
        )


def finetune_immunefm_classifier(
    embed_data: List[Tuple[List[int], List[int]]],
    labels: np.ndarray,
    class_names: List[str],
    n_markers: int,
    n_bins: int,
    checkpoint_path: str,
    output_prefix: str,
    epochs: int = 5,
    lr: float = 1e-4,
    batch_size: int = 256,
    test_size: float = 0.2,
    random_state: int = 42,
    save_conf_values: bool = False,
) -> np.ndarray:
    """Fine‑tune an ImmuneFM model with a classification head for cell type classification.

    The model is initialised from a pre‑trained checkpoint and a linear
    classification head is added on top of the CLS token.  All
    parameters of the base model and the head are fine‑tuned jointly.

    Parameters
    ----------
    embed_data : list
        List of tuples containing marker indices and binned values per cell.
    labels : np.ndarray
        Integer‑encoded class labels.
    class_names : list of str
        Class names corresponding to the labels.
    n_markers : int
        Number of markers (feature length).
    n_bins : int
        Number of discretisation bins.
    checkpoint_path : str
        Path to the pre‑trained ImmuneFM checkpoint.
    output_prefix : str
        Prefix for saving the resulting confusion matrix.
    epochs : int, optional
        Number of training epochs.  Default is 5.
    lr : float, optional
        Learning rate for the optimizer.  Default is 1e-4.
    batch_size : int, optional
        Batch size for training and evaluation.  Default is 256.
    test_size : float, optional
        Fraction of data reserved for testing.  Default is 0.2.
    random_state : int, optional
        Random seed for train/test split.  Default is 42.
    save_conf_values : bool, optional
        Whether to save the raw confusion matrix values.

    Returns
    -------
    conf : np.ndarray
        Confusion matrix of shape (n_classes, n_classes).
    """
    if ImmuneFM is None or torch is None or nn is None or optim is None or Dataset is None:
        raise ImportError(
            "PyTorch and ImmuneFM are required to fine‑tune the model. Ensure immunefm and torch are installed."
        )
    # Prepare dataset
    dataset = ImmuneFMDataset(embed_data, labels, n_markers)
    # Split indices into train and test
    if train_test_split is None:
        raise ImportError("scikit‑learn is required for train/test splitting.")
    indices = np.arange(len(labels))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        stratify=labels,
        random_state=random_state,
    )
    train_dataset = Subset(dataset, train_idx)
    test_dataset = Subset(dataset, test_idx)
    # Data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    # Instantiate model and load checkpoint
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ImmuneFM(n_markers=n_markers, n_bins=n_bins)
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state, strict=False)
    model.to(device)
    # Classification head
    d_model = model.marker_emb.embedding_dim
    clf_head = nn.Linear(d_model, len(class_names))
    clf_head.to(device)
    # Optimizer and loss
    parameters = list(model.parameters()) + list(clf_head.parameters())
    optimizer = optim.Adam(parameters, lr=lr)
    criterion = nn.CrossEntropyLoss()
    # Training loop
    for epoch in range(epochs):
        model.train()
        clf_head.train()
        total_loss = 0.0
        n_samples = 0
        for marker_ids_batch, bins_batch, mask_batch, y_batch in train_loader:
            marker_ids_batch = marker_ids_batch.to(device)
            bins_batch = bins_batch.to(device)
            mask_batch = mask_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            hidden = model(marker_ids_batch, bins_batch, mask_batch, return_hidden=True)
            # CLS token at position 0
            cls_emb = hidden[:, 0, :]
            logits = clf_head(cls_emb)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * y_batch.size(0)
            n_samples += y_batch.size(0)
        avg_loss = total_loss / max(n_samples, 1)
        print(f"Epoch {epoch + 1}/{epochs} – loss: {avg_loss:.4f}")
    # Evaluation
    model.eval()
    clf_head.eval()
    all_preds: List[np.ndarray] = []
    all_true: List[np.ndarray] = []
    with torch.no_grad():
        for marker_ids_batch, bins_batch, mask_batch, y_batch in test_loader:
            marker_ids_batch = marker_ids_batch.to(device)
            bins_batch = bins_batch.to(device)
            mask_batch = mask_batch.to(device)
            hidden = model(marker_ids_batch, bins_batch, mask_batch, return_hidden=True)
            cls_emb = hidden[:, 0, :]
            logits = clf_head(cls_emb)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.append(preds)
            all_true.append(y_batch.numpy())
    y_true = np.concatenate(all_true)
    y_pred = np.concatenate(all_preds)
    # Compute confusion matrix and balanced accuracy
    conf = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    print(f"Balanced accuracy (ImmuneFM finetune {os.path.basename(output_prefix)}): {bal_acc:.4f}")
    # Plot and save
    plot_confusion_matrix(conf, class_names, output_prefix, save_conf_values=save_conf_values)
    return conf


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Cell‑type classification using TabPFN and ImmuneFM.\n"
            "This extended script supports sampling, one‑vs‑rest classification for"
            " more than ten classes, and fine‑tuning ImmuneFM for cell type"
            " classification."
        )
    )
    parser.add_argument(
        "--adata_files",
        nargs="+",
        required=True,
        help="Path(s) to .h5ad files with expression data and celltype labels.",
    )
    parser.add_argument(
        "--vocab_json",
        required=True,
        help="Path to vocabulary JSON mapping marker names to integer IDs.",
    )
    parser.add_argument(
        "--pretrain_run_dir",
        required=True,
        help="Path to pretraining run directory containing scaler subdirectories.",
    )
    parser.add_argument(
        "--scaler_name",
        required=True,
        help="Name of the scaler subdirectory under pretrain_run_dir.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to a trained ImmuneFM checkpoint (.pt) for computing embeddings.  If omitted, embeddings are not computed.",
    )
    parser.add_argument(
        "--arcsinh_cofactor",
        type=float,
        default=5.0,
        help="Cofactor for arcsinh transformation (expression / cofactor).  Default is 5.0.",
    )
    parser.add_argument(
        "--top_class",
        type=int,
        default=None,
        help="Only keep the top K most frequent cell types (optional).  If not provided or <= 0, all cell types are considered.",
    )
    parser.add_argument(
        "--cell_exclude",
        type=str,
        default=None,
        help="Comma‑separated list of cell types to exclude (e.g. 'Beads,Cleanup5').  Applied after top_class filtering.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="results",
        help="Directory to save confusion matrix images.  Will be created if it does not exist.",
    )
    parser.add_argument(
        "--test_size",
        type=float,
        default=0.2,
        help="Fraction of data to reserve for testing (for TabPFN).  Default is 0.2.",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Random seed for train/test splitting.  Default is 42.",
    )
    parser.add_argument(
        "--batch_size_embed",
        type=int,
        default=256,
        help="Batch size for computing ImmuneFM embeddings.  Default is 256.  Larger values may improve speed but use more memory.",
    )
    parser.add_argument(
        "--sampling_ratio",
        type=float,
        default=1.0,
        help=(
            "Fraction of cells to sample from the dataset (between 0 and 1).  "
            "A value of 1.0 uses all cells.  Sampling is stratified by cell type."
        ),
    )
    parser.add_argument(
        "--finetune_epochs",
        type=int,
        default=5,
        help="Number of epochs for fine‑tuning the ImmuneFM model.  Default is 5.",
    )
    parser.add_argument(
        "--finetune_lr",
        type=float,
        default=1e-4,
        help="Learning rate for ImmuneFM fine‑tuning.  Default is 1e-4.",
    )
    parser.add_argument(
        "--finetune_batch_size",
        type=int,
        default=256,
        help="Batch size for ImmuneFM fine‑tuning.  Default is 256.",
    )
    args = parser.parse_args()

    # Parse cell_exclude into list
    exclude_list = None
    if args.cell_exclude:
        exclude_list = [ct.strip() for ct in args.cell_exclude.split(",") if ct.strip()]
    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)

    # Load vocabulary and scalers
    vocab = load_vocab(args.vocab_json)
    min_vals, max_vals, bin_edges, id2idx, n_bins = load_scalers(args.pretrain_run_dir, args.scaler_name)

    import glob
    adata_files: List[str] = []
    for p in args.adata_files:
        if os.path.isdir(p):
            files = glob.glob(os.path.join(p, "*.h5ad"))
            adata_files.extend(files)
        else:
            adata_files.append(p)
    print(f"Found {len(adata_files)} h5ad files")
    # Determine which markers are present across all datasets for TabPFN classification.
    # Only markers present in every .h5ad file and in the vocabulary/scalers will
    # be used as features for the TabPFN model.  This prevents filling
    # absent markers with zeros.
    present_marker_indices = determine_present_marker_indices(adata_files, vocab, id2idx)
    if not present_marker_indices:
        raise ValueError(
            "No common markers were found across all datasets. Cannot proceed with TabPFN classification."
        )
    print(
        f"Number of markers present in all datasets for TabPFN: {len(present_marker_indices)}"
    )

    # Count cell types
    counts = count_celltypes(adata_files)
    # Determine allowed cell types for all classes (no top_class filtering)
    allowed_celltypes_full = determine_allowed_celltypes(counts, None, exclude_list)
    if not allowed_celltypes_full:
        raise ValueError("No cell types remain after applying cell_exclude filters.")
    # Determine allowed cell types for top K (if provided)
    allowed_celltypes_top = determine_allowed_celltypes(counts, args.top_class, exclude_list)
    if not allowed_celltypes_top:
        raise ValueError(
            "No cell types remain in the top_class set after applying cell_exclude filters."
        )
    print(
        f"Allowed cell types (all classes): {len(allowed_celltypes_full)}; top classes: {len(allowed_celltypes_top)}"
    )

    # Process cells once for all allowed cell types
    print("Processing cells and computing binned features...")
    X_binned_full, y_labels_full, embed_data_full, X_raw_full = process_cells(
        adata_files=adata_files,
        vocab=vocab,
        min_vals=min_vals,
        max_vals=max_vals,
        bin_edges=bin_edges,
        id2idx=id2idx,
        arcsinh_cofactor=args.arcsinh_cofactor,
        allowed_celltypes=allowed_celltypes_full,
    )
    print(
        f"Processed {X_binned_full.shape[0]} cells (full set) with {X_binned_full.shape[1]} markers."
    )
    print("Top classes BEFORE sampling:", allowed_celltypes_top)

    # Apply sampling ratio if requested (stratified)
    if args.sampling_ratio is not None and args.sampling_ratio < 1.0:
        sample_idx = stratified_sample_indices(y_labels_full.tolist(), args.sampling_ratio, random_state=args.random_state)
        X_binned_full = X_binned_full[sample_idx]
        X_raw_full = X_raw_full[sample_idx]
        embed_data_full = [embed_data_full[i] for i in sample_idx]
        y_labels_full = y_labels_full[sample_idx]
        print(f"After sampling ratio {args.sampling_ratio}, {len(y_labels_full)} cells remain.")

    # --------------------------------------------------
    # Remove rare classes (too few samples for stratified split)
    # --------------------------------------------------
    from collections import Counter

    min_samples_per_class = 2  # you can increase to 5 if you want more stability

    counts = Counter(y_labels_full)

    valid_classes = {cls for cls, cnt in counts.items() if cnt >= min_samples_per_class}

    # Filter dataset
    valid_indices = [i for i, lbl in enumerate(y_labels_full) if lbl in valid_classes]

    X_binned_full = X_binned_full[valid_indices]
    X_raw_full = X_raw_full[valid_indices]
    embed_data_full = [embed_data_full[i] for i in valid_indices]
    y_labels_full = y_labels_full[valid_indices]

    print(f"After removing rare classes (<{min_samples_per_class} samples):")
    print(f"Remaining cells: {len(y_labels_full)}")
    print(f"Remaining classes: {len(set(y_labels_full))}")

    print("Unique labels AFTER sampling:", np.unique(y_labels_full))
    # Restrict raw features for TabPFN to markers present in all datasets.
    # This prevents the TabPFN model from seeing columns of zeros corresponding to
    # absent markers.
    X_raw_full_tabpfn = X_raw_full[:, present_marker_indices]

    # Encode labels for full dataset
    if LabelEncoder is None:
        raise ImportError("scikit‑learn is required to encode labels.")
    le_full = LabelEncoder()
    y_full_int = le_full.fit_transform(y_labels_full)
    class_names_full = le_full.classes_.tolist()
    print(f"Number of classes in full dataset: {len(class_names_full)}")

    # Derive top K dataset from the full dataset
    top_set = set(allowed_celltypes_top)
    indices_top: List[int] = [i for i, lbl in enumerate(y_labels_full) if lbl in top_set]
    if not indices_top:
        raise ValueError("No cells belong to the top K classes after sampling and filtering.")
    X_raw_top = X_raw_full[indices_top]
    X_binned_top = X_binned_full[indices_top]
    embed_data_top = [embed_data_full[i] for i in indices_top]
    # Restrict top‑dataset raw features for TabPFN to the common markers
    X_raw_top_tabpfn = X_raw_full_tabpfn[indices_top]
    y_labels_top = y_labels_full[indices_top]
    # Encode labels for top dataset
    le_top = LabelEncoder()
    y_top_int = le_top.fit_transform(y_labels_top)
    class_names_top = le_top.classes_.tolist()
    print(f"Number of classes in top dataset: {len(class_names_top)}")

    # -------------------------------------------------------------------------
    # TabPFN classification on raw features
    # -------------------------------------------------------------------------
    print("\n[TabPFN] Training on raw (scaled) features – Top classes")
    prefix_raw_top = os.path.join(args.output_dir, "tabpfn_raw_top")
    train_and_evaluate_tabpfn(
        X=X_raw_top_tabpfn,
        y=y_top_int,
        class_names=class_names_top,
        output_prefix=prefix_raw_top,
        test_size=args.test_size,
        random_state=args.random_state,
        save_conf_values=True,
    )
    # If there are more than 10 classes, perform one‑vs‑rest classification on full set
    if len(class_names_full) > len(class_names_top):
        print("\n[TabPFN] Training on raw (scaled) features – All classes (One‑Vs‑Rest)")
        prefix_raw_full = os.path.join(args.output_dir, "tabpfn_raw_full")
        train_and_evaluate_tabpfn_ovr(
            X=X_raw_full_tabpfn,
            y=y_full_int,
            class_names=class_names_full,
            output_prefix=prefix_raw_full,
            test_size=args.test_size,
            random_state=args.random_state,
            save_conf_values=True,
        )
    else:
        # If the number of classes <= top_class, still compute confusion matrix without OVR
        print("\n[TabPFN] Training on raw (scaled) features – All classes (no OVR required)")
        prefix_raw_full = os.path.join(args.output_dir, "tabpfn_raw_full")
        train_and_evaluate_tabpfn(
            X=X_raw_full_tabpfn,
            y=y_full_int,
            class_names=class_names_full,
            output_prefix=prefix_raw_full,
            test_size=args.test_size,
            random_state=args.random_state,
            save_conf_values=True,
        )

    # -------------------------------------------------------------------------
    # Compute ImmuneFM embeddings (only if checkpoint is provided)
    # -------------------------------------------------------------------------
    if args.checkpoint:
        if ImmuneFM is None or torch is None:
            print(
                "ImmuneFM or PyTorch not available; skipping embedding computation.\n"
                "Install immunefm and torch to enable embedding classification."
            )
        else:
            print("\nComputing ImmuneFM embeddings for the sampled cells...")
            embeddings_full = compute_immunefm_embeddings(
                embed_data=embed_data_full,
                n_markers=len(min_vals),
                n_bins=n_bins,
                checkpoint_path=args.checkpoint,
                batch_size=args.batch_size_embed,
            )
            print(f"Computed full embeddings of shape {embeddings_full.shape}.")
            # Derive top subset of embeddings
            embeddings_top = embeddings_full[indices_top]
            # TabPFN on embeddings – top classes
            print("\n[TabPFN] Training on ImmuneFM embeddings – Top classes")
            prefix_emb_top = os.path.join(args.output_dir, "tabpfn_embeddings_top")
            train_and_evaluate_tabpfn(
                X=embeddings_top,
                y=y_top_int,
                class_names=class_names_top,
                output_prefix=prefix_emb_top,
                test_size=args.test_size,
                random_state=args.random_state,
                save_conf_values=True,
            )
            # TabPFN on embeddings – all classes (OVR or regular depending on number of classes)
            if len(class_names_full) > len(class_names_top):
                print("\n[TabPFN] Training on ImmuneFM embeddings – All classes (One‑Vs‑Rest)")
                prefix_emb_full = os.path.join(args.output_dir, "tabpfn_embeddings_full")
                train_and_evaluate_tabpfn_ovr(
                    X=embeddings_full,
                    y=y_full_int,
                    class_names=class_names_full,
                    output_prefix=prefix_emb_full,
                    test_size=args.test_size,
                    random_state=args.random_state,
                    save_conf_values=True,
                )
            else:
                print("\n[TabPFN] Training on ImmuneFM embeddings – All classes (no OVR required)")
                prefix_emb_full = os.path.join(args.output_dir, "tabpfn_embeddings_full")
                train_and_evaluate_tabpfn(
                    X=embeddings_full,
                    y=y_full_int,
                    class_names=class_names_full,
                    output_prefix=prefix_emb_full,
                    test_size=args.test_size,
                    random_state=args.random_state,
                    save_conf_values=True,
                )
    else:
        print("\nNo ImmuneFM checkpoint provided; skipping embedding classification.")

    # -------------------------------------------------------------------------
    # Fine‑tuning ImmuneFM with a classification head
    # -------------------------------------------------------------------------
    if args.checkpoint:
        if ImmuneFM is None or torch is None or nn is None:
            print(
                "ImmuneFM or PyTorch not available; skipping fine‑tuning.\n"
                "Install immunefm and torch to enable ImmuneFM fine‑tuning."
            )
        else:
            # Fine‑tune on full dataset
            print("\n[ImmuneFM Fine‑tune] Training on all classes")
            prefix_imm_full = os.path.join(args.output_dir, "immunefm_finetune_full")
            finetune_immunefm_classifier(
                embed_data=embed_data_full,
                labels=y_full_int,
                class_names=class_names_full,
                n_markers=len(min_vals),
                n_bins=n_bins,
                checkpoint_path=args.checkpoint,
                output_prefix=prefix_imm_full,
                epochs=args.finetune_epochs,
                lr=args.finetune_lr,
                batch_size=args.finetune_batch_size,
                test_size=args.test_size,
                random_state=args.random_state,
                save_conf_values=True,
            )
            # Fine‑tune on top K dataset (if top classes smaller than full)
            print("\n[ImmuneFM Fine‑tune] Training on top classes")
            prefix_imm_top = os.path.join(args.output_dir, "immunefm_finetune_top")
            finetune_immunefm_classifier(
                embed_data=embed_data_top,
                labels=y_top_int,
                class_names=class_names_top,
                n_markers=len(min_vals),
                n_bins=n_bins,
                checkpoint_path=args.checkpoint,
                output_prefix=prefix_imm_top,
                epochs=args.finetune_epochs,
                lr=args.finetune_lr,
                batch_size=args.finetune_batch_size,
                test_size=args.test_size,
                random_state=args.random_state,
                save_conf_values=True,
            )
    else:
        print("\nNo ImmuneFM checkpoint provided; skipping fine‑tuning.")

    # -------------------------------------------------------------------------
    # Logistic regression classification on raw features
    # -------------------------------------------------------------------------
    print("\n[LogReg] Training on raw (scaled) features – Top classes")
    prefix_logreg_raw_top = os.path.join(args.output_dir, "logreg_raw_top")
    train_and_evaluate_logistic(
        X=X_raw_top_tabpfn,
        y=y_top_int,
        class_names=class_names_top,
        output_prefix=prefix_logreg_raw_top,
        test_size=args.test_size,
        random_state=args.random_state,
        save_conf_values=True,
    )
    if len(class_names_full) > len(class_names_top):
        print("\n[LogReg] Training on raw (scaled) features – All classes (One‑Vs‑Rest)")
        prefix_logreg_raw_full = os.path.join(args.output_dir, "logreg_raw_full")
        train_and_evaluate_logistic_ovr(
            X=X_raw_full_tabpfn,
            y=y_full_int,
            class_names=class_names_full,
            output_prefix=prefix_logreg_raw_full,
            test_size=args.test_size,
            random_state=args.random_state,
            save_conf_values=True,
        )
    else:
        print("\n[LogReg] Training on raw (scaled) features – All classes (no OVR required)")
        prefix_logreg_raw_full = os.path.join(args.output_dir, "logreg_raw_full")
        train_and_evaluate_logistic(
            X=X_raw_full_tabpfn,
            y=y_full_int,
            class_names=class_names_full,
            output_prefix=prefix_logreg_raw_full,
            test_size=args.test_size,
            random_state=args.random_state,
            save_conf_values=True,
        )

    # -------------------------------------------------------------------------
    # ImmuneFM embeddings and logistic regression (similar to TabPFN on embeddings)
    # -------------------------------------------------------------------------
    if args.checkpoint:
        # Compute embeddings_full and embeddings_top exactly as in original script.
        # TabPFN on embeddings (unchanged) ...
        # Now logistic regression on embeddings:
        print("\n[LogReg] Training on ImmuneFM embeddings – Top classes")
        prefix_logreg_emb_top = os.path.join(args.output_dir, "logreg_embeddings_top")
        train_and_evaluate_logistic(
            X=embeddings_top,
            y=y_top_int,
            class_names=class_names_top,
            output_prefix=prefix_logreg_emb_top,
            test_size=args.test_size,
            random_state=args.random_state,
            save_conf_values=True,
        )
        if len(class_names_full) > len(class_names_top):
            print("\n[LogReg] Training on ImmuneFM embeddings – All classes (One‑Vs‑Rest)")
            prefix_logreg_emb_full = os.path.join(args.output_dir, "logreg_embeddings_full")
            train_and_evaluate_logistic_ovr(
                X=embeddings_full,
                y=y_full_int,
                class_names=class_names_full,
                output_prefix=prefix_logreg_emb_full,
                test_size=args.test_size,
                random_state=args.random_state,
                save_conf_values=True,
            )
        else:
            print("\n[LogReg] Training on ImmuneFM embeddings – All classes (no OVR required)")
            prefix_logreg_emb_full = os.path.join(args.output_dir, "logreg_embeddings_full")
            train_and_evaluate_logistic(
                X=embeddings_full,
                y=y_full_int,
                class_names=class_names_full,
                output_prefix=prefix_logreg_emb_full,
                test_size=args.test_size,
                random_state=args.random_state,
                save_conf_values=True,
            )

if __name__ == "__main__":
    main()