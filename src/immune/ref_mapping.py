#!/usr/bin/env python3

"""
reference_mapping.py
=====================

This script performs reference mapping between a reference and query single-cell datasets
using a pre-trained ImmuneFM model. It samples an equal number of cells from each input file, 
selects common markers based on a provided vocabulary and pretraining scalers, applies arcsinh 
transformation and min–max scaling, and visualizes the raw and embedding features with t-SNE. 
Learned embeddings are extracted from the ImmuneFM checkpoint and used for k-nearest neighbours 
mapping from the reference to the query dataset. The script saves t-SNE coordinates, confusion 
matrices and other values to an output directory and plots the results.

Example usage:
    python reference_mapping.py \
        --reference ref_data1.h5ad ref_data2.h5ad \
        --query query_data1.h5ad \
        --vocab_json vocab.json \
        --pretrain_run_dir runs/immune_fm \
        --scaler_name scaler_robust__uniform \
        --checkpoint path/to/immune_fm.pt \
        --cells_per_file 1000 \
        --k_neighbors 10 \
        --output_dir output

Requirements:
    anndata, numpy, pandas, matplotlib, scikit-learn, torch, ImmuneFM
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
    from sklearn.manifold import TSNE  # type: ignore
    from sklearn.neighbors import NearestNeighbors  # type: ignore
    from sklearn.preprocessing import LabelEncoder  # type: ignore
    from sklearn.metrics import confusion_matrix, accuracy_score  # type: ignore
except ImportError:
    TSNE = None  # type: ignore
    NearestNeighbors = None  # type: ignore
    LabelEncoder = None  # type: ignore
    confusion_matrix = None  # type: ignore
    accuracy_score = None  # type: ignore

try:
    from models.immunefm import ImmuneFM  # type: ignore
except Exception:
    ImmuneFM = None  # type: ignore


def load_vocab(vocab_json: str) -> Dict[str, int]:
    """Load vocabulary mapping marker names to integer IDs."""
    with open(vocab_json, "r") as f:
        vocab_data = json.load(f)
    return {str(k): int(v) for k, v in vocab_data.items()}


def load_scalers(
    pretrain_run_dir: str, scaler_name: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[int, int], int]:
    """
    Load pretraining scalers for marker-wise min/max and bin edges.

    The scalers must reside under {pretrain_run_dir}/{scaler_name} and contain
    min_per_marker.npy, max_per_marker.npy, bin_edges.npy, and marker_ids.npy.
    """
    scaler_path = os.path.join(pretrain_run_dir, scaler_name)
    min_path = os.path.join(scaler_path, "min_per_marker.npy")
    max_path = os.path.join(scaler_path, "max_per_marker.npy")
    edges_path = os.path.join(scaler_path, "bin_edges.npy")
    ids_path = os.path.join(scaler_path, "marker_ids.npy")
    if not (os.path.isfile(min_path) and os.path.isfile(max_path)
            and os.path.isfile(edges_path) and os.path.isfile(ids_path)):
        raise FileNotFoundError(
            f"Scaler files not found in {scaler_path}. Expected min_per_marker.npy, "
            "max_per_marker.npy, bin_edges.npy and marker_ids.npy."
        )
    min_vals = np.load(min_path)
    max_vals = np.load(max_path)
    bin_edges = np.load(edges_path)
    marker_ids = np.load(ids_path)
    id2idx = {int(mid): idx for idx, mid in enumerate(marker_ids)}
    n_bins = bin_edges.shape[1] - 1
    return min_vals, max_vals, bin_edges, id2idx, n_bins


def expand_files(paths: List[str]) -> List[str]:
    """Expand a list of file or directory paths into a list of .h5ad files."""
    import glob

    files: List[str] = []
    for p in paths:
        if os.path.isdir(p):
            files.extend(sorted(glob.glob(os.path.join(p, "*.h5ad"))))
        else:
            files.append(p)
    return files


def find_common_marker_ids(
    files: List[str], vocab: Dict[str, int], id2idx: Dict[int, int]
) -> Set[int]:
    """
    Determine the set of marker IDs present in all datasets and in the scalers.

    Parameters
    ----------
    files : list of str
        Paths to .h5ad files.
    vocab : dict
        Mapping from marker name to global marker ID.
    id2idx : dict
        Mapping from global marker ID to index in the scaler arrays.

    Returns
    -------
    common_ids : set of int
        Set of global marker IDs that are present in every dataset and in scalers.
    """
    if anndata is None:
        raise ImportError("anndata is required to read .h5ad files.")
    common_ids: Set[int] = set()
    for i, path in enumerate(files):
        ad = anndata.read_h5ad(path)
        if "marker_name" in ad.var:
            marker_names = ad.var["marker_name"].astype(str).tolist()
        else:
            marker_names = list(map(str, ad.var_names))
        ids = {
            vocab[name]
            for name in marker_names
            if name in vocab and vocab[name] in id2idx
        }
        if i == 0:
            common_ids = ids
        else:
            common_ids &= ids
        if not common_ids:
            break
    return common_ids


def process_dataset(
    file: str,
    common_ids: List[int],
    vocab: Dict[str, int],
    id2idx: Dict[int, int],
    min_vals: np.ndarray,
    max_vals: np.ndarray,
    bin_edges: np.ndarray,
    arcsinh_cofactor: float,
    cells_per_file: int,
    random_state: int = 42,
) -> Tuple[np.ndarray, List[Tuple[List[int], List[int]]], List[str], List[str]]:
    """
    Process a single .h5ad file to extract raw scaled features and embedding data.

    Returns
    -------
    features_raw : np.ndarray, shape (n_cells, n_common_markers)
        Continuous scaled expression values for the common markers (0..1).
    embed_data : list of (list[int], list[int])
        For each cell, a tuple containing a list of marker indices and binned values.
    cell_types : list of str
        Cell type labels for each processed cell.
    dataset_labels : list of str
        Name of the source file for each processed cell (used to colour t‑SNE).
    """
    if anndata is None:
        raise ImportError("anndata is required to read .h5ad files.")
    ad = anndata.read_h5ad(file)
    n_cells_total = ad.n_obs
    rng = np.random.default_rng(random_state)
    # Sample cells_per_file or all cells if fewer
    if cells_per_file is not None and cells_per_file > 0 and cells_per_file < n_cells_total:
        idxs = rng.choice(n_cells_total, size=cells_per_file, replace=False)
    else:
        idxs = np.arange(n_cells_total)
    # Determine marker names and mapping to global IDs
    if "marker_name" in ad.var:
        marker_names = ad.var["marker_name"].astype(str).tolist()
    else:
        marker_names = list(map(str, ad.var_names))
    gid_to_col = {}
    for col_idx, m_name in enumerate(marker_names):
        gid = vocab.get(m_name)
        if gid is not None and gid in common_ids:
            gid_to_col[gid] = col_idx
    # Predefine arrays
    n_common = len(common_ids)
    features_raw = np.zeros((len(idxs), n_common), dtype=np.float32)
    embed_data: List[Tuple[List[int], List[int]]] = []
    cell_types: List[str] = []
    dataset_labels: List[str] = []
    # Sorted list of common IDs to ensure consistent order across datasets
    common_sorted = sorted(common_ids)
    for i, cell_idx in enumerate(idxs):
        # Use lineage if available, else fallback
        if "celltype_lineage" in ad.obs:
            ct = ad.obs["celltype_lineage"].iloc[cell_idx]
        else:
            ct = ad.obs["celltype"].iloc[cell_idx]

        cell_types.append(str(ct))
        dataset_labels.append(os.path.basename(file))
        # Access expression vector
        expr = ad.X[cell_idx]
        if hasattr(expr, "toarray"):
            expr_arr = expr.toarray().ravel().astype(np.float32)
        else:
            expr_arr = np.asarray(expr).ravel().astype(np.float32)
        # arcsinh transform
        expr_arr = np.arcsinh(expr_arr / arcsinh_cofactor).astype(np.float32)
        m_idx_list: List[int] = []
        bin_vals_list: List[int] = []
        for j, gid in enumerate(common_sorted):
            col = gid_to_col.get(gid)
            if col is None:
                # Missing in this dataset – remain zero
                continue
            val = float(expr_arr[col])
            m_idx = id2idx[gid]
            mn = float(min_vals[m_idx])
            mx = float(max_vals[m_idx])
            scaled = (val - mn) / (mx - mn + 1e-6)
            if scaled < 0.0:
                scaled = 0.0
            elif scaled > 1.0:
                scaled = 1.0
            features_raw[i, j] = scaled
            # Determine bin index
            edges = bin_edges[m_idx]
            b = int(np.searchsorted(edges, scaled, side="right")) - 1
            if b < 0:
                b = 0
            elif b >= len(edges) - 1:
                b = len(edges) - 2
            m_idx_list.append(m_idx)
            bin_vals_list.append(b)
        embed_data.append((m_idx_list, bin_vals_list))
    return features_raw, embed_data, cell_types, dataset_labels


def compute_immunefm_embeddings(
    embed_data: List[Tuple[List[int], List[int]]],
    n_markers: int,
    n_bins: int,
    checkpoint_path: str,
    batch_size: int = 256,
) -> np.ndarray:
    """
    Compute ImmuneFM embeddings for a list of cells.

    Each cell is represented by a pair of lists: the first contains marker indices
    (according to the pretraining scaler ordering), and the second contains the
    corresponding binned values. Missing markers (those not present in the list)
    are masked by assigning a special value ``-1`` and setting the attention mask
    to zero.

    Parameters
    ----------
    embed_data : list of (list[int], list[int])
        For each cell, a tuple of marker indices and binned values.
    n_markers : int
        Total number of markers (length of the full feature vector).
    n_bins : int
        Number of bins used for discretisation.
    checkpoint_path : str
        Path to the ImmuneFM checkpoint (.pt) to load.
    batch_size : int, optional
        Number of cells to process per batch.

    Returns
    -------
    embeddings : np.ndarray, shape (n_cells, d_model)
        CLS token embeddings for each cell.
    """
    if ImmuneFM is None:
        raise ImportError("ImmuneFM could not be imported. Ensure immunefm.py is in your path.")
    if torch is None:
        raise ImportError("PyTorch is required to compute ImmuneFM embeddings.")
    if not checkpoint_path or not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    # Load model
    model = ImmuneFM(n_markers=n_markers, n_bins=n_bins)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state, strict=False)
    model.to(device)
    model.eval()
    n_cells = len(embed_data)
    d_model = model.marker_emb.embedding_dim
    marker_ids_template = torch.arange(n_markers, dtype=torch.long, device=device).unsqueeze(0)
    embeddings = np.zeros((n_cells, d_model), dtype=np.float32)
    with torch.no_grad():
        for start in range(0, n_cells, batch_size):
            end = min(start + batch_size, n_cells)
            batch_size_actual = end - start
            bins_batch = np.full((batch_size_actual, n_markers), -1, dtype=np.int64)
            mask_batch = np.zeros((batch_size_actual, n_markers), dtype=np.int64)
            for i, (m_idx_list, bin_vals_list) in enumerate(embed_data[start:end]):
                for m_idx, bval in zip(m_idx_list, bin_vals_list):
                    bins_batch[i, m_idx] = bval
                    mask_batch[i, m_idx] = 1
            bins_tensor = torch.from_numpy(bins_batch).to(device)
            mask_tensor = torch.from_numpy(mask_batch).to(device)
            marker_ids = marker_ids_template.expand(batch_size_actual, -1)
            hidden = model(marker_ids, bins_tensor, mask_tensor, return_hidden=True)
            cls_emb = hidden[:, 0, :].cpu().numpy()
            embeddings[start:end] = cls_emb
    return embeddings


def run_tsne(data: np.ndarray, random_state: int = 42, perplexity: float = 30.0) -> np.ndarray:
    """Perform t-SNE dimensionality reduction on the given data."""
    if TSNE is None:
        raise ImportError("scikit-learn is required for t-SNE.")
    tsne = TSNE(n_components=2, random_state=random_state, perplexity=perplexity)
    coords = tsne.fit_transform(data)
    return coords


def plot_tsne(
    coords: np.ndarray,
    labels: List[str],
    title: str,
    output_path: str,
    figsize: Tuple[float, float] = (6, 5),
    dpi: int = 100,
) -> None:
    """Plot a 2D t-SNE scatter coloured by categorical labels."""
    if plt is None:
        raise ImportError("matplotlib is required for plotting.")
    unique_labels = sorted(set(labels))
    # assign a colour per label
    import matplotlib.cm as cm

    cmap = cm.get_cmap("tab20", len(unique_labels))
    label_to_color = {lab: cmap(i) for i, lab in enumerate(unique_labels)}
    fig = plt.figure(figsize=figsize, dpi=dpi)
    ax = fig.add_subplot(111)
    for lab in unique_labels:
        idxs = [i for i, l in enumerate(labels) if l == lab]
        ax.scatter(
            coords[idxs, 0],
            coords[idxs, 1],
            s=5,
            c=[label_to_color[lab]],
            label=lab,
            alpha=0.8,
        )
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(
        title="Category",
        loc="best",
        markerscale=2,
        fontsize="small",
        ncol=1,
        frameon=False,
    )
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def knn_reference_mapping(
    ref_embeddings: np.ndarray,
    ref_labels: List[str],
    query_embeddings: np.ndarray,
    query_labels: List[str],
    k: int = 10,
) -> Tuple[List[str], float, np.ndarray, List[str]]:
    """
    Perform k-nearest neighbours reference mapping.

    For each query cell, the label of the majority of its k nearest neighbours in
    the reference dataset is assigned as the predicted label. Accuracy and
    confusion matrix are computed against the true query labels.

    Returns
    -------
    predictions : list of str
        Predicted labels for the query cells.
    accuracy : float
        Accuracy of the mapping.
    conf : np.ndarray
        Confusion matrix of shape (n_classes, n_classes) where rows correspond to
        true labels and columns to predicted labels.
    class_names : list of str
        Sorted unique class labels used in the confusion matrix.
    """
    if NearestNeighbors is None or confusion_matrix is None or accuracy_score is None:
        raise ImportError("scikit-learn is required for KNN mapping.")
    # Fit nearest neighbor index on reference embeddings
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(ref_embeddings)
    distances, indices = nn.kneighbors(query_embeddings)
    # For each query cell, determine majority label among neighbors
    from collections import Counter

    predictions: List[str] = []
    for idx in indices:
        neighbor_labels = [ref_labels[i] for i in idx]
        pred = Counter(neighbor_labels).most_common(1)[0][0]
        predictions.append(pred)
    accuracy = accuracy_score(query_labels, predictions)
    # Encode string labels to integers for confusion matrix
    class_names = sorted(set(query_labels) | set(predictions))
    le = LabelEncoder()
    le.fit(class_names)
    y_true = le.transform(query_labels)
    y_pred = le.transform(predictions)
    conf = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    return predictions, accuracy, conf, class_names


def save_np_csv(data: np.ndarray, file_prefix: str) -> None:
    """Save a numpy array to .npy and .csv files with the given prefix."""
    np.save(f"{file_prefix}.npy", data)
    pd.DataFrame(data).to_csv(f"{file_prefix}.csv", index=False, header=False)


def save_list(data: List[str], file_path: str) -> None:
    """Save a list of strings to a text file (one per line)."""
    with open(file_path, "w") as f:
        for item in data:
            f.write(str(item) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Reference mapping using ImmuneFM embeddings.")
    parser.add_argument(
        "--reference",
        nargs="+",
        required=True,
        help="One or more reference .h5ad files or directories containing .h5ad files.",
    )
    parser.add_argument(
        "--query",
        nargs="+",
        required=True,
        help="One or more query .h5ad files or directories containing .h5ad files.",
    )
    parser.add_argument(
        "--cells_per_file",
        type=int,
        default=1000,
        help="Number of cells to sample from each file. If the dataset has fewer cells, all are used.",
    )
    parser.add_argument(
        "--vocab_json",
        required=True,
        help="Path to vocab.json mapping marker names to global IDs.",
    )
    parser.add_argument(
        "--pretrain_run_dir",
        required=True,
        help="Directory containing pretraining scalers.",
    )
    parser.add_argument(
        "--scaler_name",
        required=True,
        help="Subdirectory in pretrain_run_dir with scaler files.",
    )
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to ImmuneFM checkpoint to load for embedding extraction.",
    )
    parser.add_argument(
        "--arcsinh_cofactor",
        type=float,
        default=5.0,
        help="Cofactor for arcsinh transformation (default: 5.0).",
    )
    parser.add_argument(
        "--k_neighbors",
        type=int,
        default=10,
        help="Number of nearest neighbors for KNN mapping (default: 10).",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory to save outputs (plots, arrays, confusion matrices).",
    )
    parser.add_argument(
        "--random_state",
        type=int,
        default=42,
        help="Random seed for sampling and t-SNE.",
    )
    args = parser.parse_args()

    # Ensure output directory exists
    os.makedirs(args.output_dir, exist_ok=True)

    # Expand files
    ref_files = expand_files(args.reference)
    query_files = expand_files(args.query)
    if not ref_files:
        raise ValueError("No reference files found.")
    if not query_files:
        raise ValueError("No query files found.")

    # Load vocab and scalers
    vocab = load_vocab(args.vocab_json)
    min_vals, max_vals, bin_edges, id2idx, n_bins = load_scalers(
        args.pretrain_run_dir, args.scaler_name
    )

    # Determine common marker IDs across all files (reference + query)
    all_files = ref_files + query_files
    common_ids_set = find_common_marker_ids(all_files, vocab, id2idx)
    if not common_ids_set:
        raise RuntimeError(
            "No common markers found across datasets. "
            "Ensure that your reference and query datasets share some markers and "
            "that these markers exist in vocab.json and scalers."
        )
    print(f"Number of common markers: {len(common_ids_set)}")

    # Process reference files
    ref_features_list: List[np.ndarray] = []
    ref_embed_list: List[Tuple[List[int], List[int]]] = []
    ref_labels: List[str] = []
    ref_dataset_labels: List[str] = []
    for file in ref_files:
        features_raw, embed_data, cell_types, dataset_labels = process_dataset(
            file=file,
            common_ids=common_ids_set,
            vocab=vocab,
            id2idx=id2idx,
            min_vals=min_vals,
            max_vals=max_vals,
            bin_edges=bin_edges,
            arcsinh_cofactor=args.arcsinh_cofactor,
            cells_per_file=args.cells_per_file,
            random_state=args.random_state,
        )
        ref_features_list.append(features_raw)
        ref_embed_list.extend(embed_data)
        ref_labels.extend(cell_types)
        ref_dataset_labels.extend(dataset_labels)
        print(f"Loaded reference file {file}: {features_raw.shape[0]} cells")

    # Process query files
    query_features_list: List[np.ndarray] = []
    query_embed_list: List[Tuple[List[int], List[int]]] = []
    query_labels: List[str] = []
    query_dataset_labels: List[str] = []
    for file in query_files:
        features_raw, embed_data, cell_types, dataset_labels = process_dataset(
            file=file,
            common_ids=common_ids_set,
            vocab=vocab,
            id2idx=id2idx,
            min_vals=min_vals,
            max_vals=max_vals,
            bin_edges=bin_edges,
            arcsinh_cofactor=args.arcsinh_cofactor,
            cells_per_file=args.cells_per_file,
            random_state=args.random_state,
        )
        query_features_list.append(features_raw)
        query_embed_list.extend(embed_data)
        query_labels.extend(cell_types)
        query_dataset_labels.extend(dataset_labels)
        print(f"Loaded query file {file}: {features_raw.shape[0]} cells")

    # Concatenate raw features for t-SNE
    features_raw_all = np.concatenate(ref_features_list + query_features_list, axis=0)
    dataset_labels_all = (
        ["ref_" + lbl for lbl in ref_dataset_labels]
        + ["qry_" + lbl for lbl in query_dataset_labels]
    )
    cell_types_all = ref_labels + query_labels

    # Compute t-SNE on raw features
    print("Running t-SNE on raw scaled features...")
    tsne_raw = run_tsne(features_raw_all, random_state=args.random_state, perplexity=30.0)
    # Save t-SNE coordinates and labels
    np.save(os.path.join(args.output_dir, "tsne_raw.npy"), tsne_raw)
    save_list(dataset_labels_all, os.path.join(args.output_dir, "tsne_raw_dataset_labels.txt"))
    save_list(cell_types_all, os.path.join(args.output_dir, "tsne_raw_cell_types.txt"))
    # Plot t-SNE coloured by dataset and by cell type
    plot_tsne(
        coords=tsne_raw,
        labels=dataset_labels_all,
        title="t-SNE (raw features) – by dataset",
        output_path=os.path.join(args.output_dir, "tsne_raw_by_dataset.png"),
    )
    plot_tsne(
        coords=tsne_raw,
        labels=cell_types_all,
        title="t-SNE (raw features) – by cell type",
        output_path=os.path.join(args.output_dir, "tsne_raw_by_celltype.png"),
    )

    # Compute embeddings using ImmuneFM
    print("Computing ImmuneFM embeddings...")
    embed_all = ref_embed_list + query_embed_list
    embeddings_all = compute_immunefm_embeddings(
        embed_data=embed_all,
        n_markers=len(min_vals),
        n_bins=n_bins,
        checkpoint_path=args.checkpoint,
        batch_size=256,
    )
    # Split embeddings into reference and query sets
    n_ref_cells = sum(feat.shape[0] for feat in ref_features_list)
    ref_embeddings = embeddings_all[:n_ref_cells]
    query_embeddings = embeddings_all[n_ref_cells:]
    # Save embeddings
    np.save(os.path.join(args.output_dir, "embeddings_reference.npy"), ref_embeddings)
    np.save(os.path.join(args.output_dir, "embeddings_query.npy"), query_embeddings)

    # t-SNE on embeddings
    print("Running t-SNE on ImmuneFM embeddings...")
    tsne_emb = run_tsne(embeddings_all, random_state=args.random_state, perplexity=30.0)
    np.save(os.path.join(args.output_dir, "tsne_embeddings.npy"), tsne_emb)
    # Plot embeddings t-SNE
    plot_tsne(
        coords=tsne_emb,
        labels=dataset_labels_all,
        title="t-SNE (ImmuneFM embeddings) – by dataset",
        output_path=os.path.join(args.output_dir, "tsne_emb_by_dataset.png"),
    )
    plot_tsne(
        coords=tsne_emb,
        labels=cell_types_all,
        title="t-SNE (ImmuneFM embeddings) – by cell type",
        output_path=os.path.join(args.output_dir, "tsne_emb_by_celltype.png"),
    )

    # Perform KNN mapping
    print("Performing KNN reference mapping...")
    predictions, acc, conf, class_names = knn_reference_mapping(
        ref_embeddings=ref_embeddings,
        ref_labels=ref_labels,
        query_embeddings=query_embeddings,
        query_labels=query_labels,
        k=args.k_neighbors,
    )
    print(f"KNN mapping accuracy: {acc:.4f}")
    # Save predictions and confusion matrix
    save_list(predictions, os.path.join(args.output_dir, "knn_predictions.txt"))
    np.save(os.path.join(args.output_dir, "knn_confusion_matrix.npy"), conf)
    pd.DataFrame(conf, index=class_names, columns=class_names).to_csv(
        os.path.join(args.output_dir, "knn_confusion_matrix.csv")
    )
    # Plot confusion matrix
    if plt is not None:
        fig = plt.figure(figsize=(6, 5))
        ax = fig.add_subplot(111)
        im = ax.imshow(conf, interpolation="nearest", cmap="Blues")
        ax.set_title("KNN Reference Mapping Confusion Matrix")
        tick_marks = np.arange(len(class_names))
        ax.set_xticks(tick_marks)
        ax.set_xticklabels(class_names, rotation=45, ha="right")
        ax.set_yticks(tick_marks)
        ax.set_yticklabels(class_names)
        # annotate cells
        for i in range(len(class_names)):
            for j in range(len(class_names)):
                ax.text(
                    j,
                    i,
                    str(conf[i, j]),
                    ha="center",
                    va="center",
                    color="white" if conf[i, j] > conf.max() / 2.0 else "black",
                )
        fig.tight_layout()
        fig.savefig(os.path.join(args.output_dir, "knn_confusion_matrix.png"))
        plt.close(fig)


if __name__ == "__main__":
    main()